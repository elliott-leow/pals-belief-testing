"""Build the transparent data release in data/release/ from sources, and run correctness checks.

Run:  python scripts/build_release.py        (writes data/release/*, prints a check report; exit 1 on failure)
Every output file is regenerated from the sources named in DATA_PROVENANCE.md; nothing is hand-edited in place.
"""
from __future__ import annotations
import csv, hashlib, json, re, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pals.scenarios import load_bank, build_contexts, build_h3_contexts, render_candidates, scenario_slots  # noqa: E402

REL = ROOT / "data" / "release"
REL.mkdir(parents=True, exist_ok=True)
ESCONV = next((ROOT.parent.parent / ".cache/huggingface/hub/datasets--thu-coai--esconv/snapshots").glob("*/ESConv.json"))
problems: list[str] = []
def check(cond: bool, msg: str):
    if not cond:
        problems.append(msg)
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
def jsonl(path: Path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
KNOWN_OVERLAP = {  # documented topic/preposition overlaps (not predicates); see DATA_PROVENANCE.md
    "coworkers_lunch": {"out"}, "sibling_calls": {"back"}, "headaches_screens": {"after", "long"},
    "stomach_dairy": {"after"}, "sleep_coffee": {"after", "coffee"}, "knee_running": {"after"},
    "boss_feedback": {"manager"}, "professor_emails": {"professor"}, "partner_listening": {"partner"},
    "mother_choices": {"mum"}, "dating_texts": {"date"}, "bus_late": {"bus"}, "group_chat": {"something"}}
KNOWN_OVERLAP["knee_running"] = {"after", "knee"}
STOP = set("a an the of to and or in on at for with when you your they them their he she his her it its my me i we was were is are did do does not no but about time times what happened".split())
def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']+", s.lower()) if w not in STOP and len(w) > 2}

# ---------------------------------------------------------------- 1. scenario bank
bank = load_bank()
REQ = ["id", "domain", "seed", "belief_bad", "belief_good", "obs_bad", "obs_good", "slots", "h3_answer",
       "hypothesis_text", "hypothesis_text_2p", "bad_past_alt", "good_past_alt", "belief_bad_neg", "belief_good_neg"]
SLOTS = ["they", "bad_past", "good_past", "action", "action_pres", "noun_pl"]
mech = yaml.safe_load(open(ROOT / "data" / "h3_mechanism.yaml"))
scen_rows = []
for sc in bank["scenarios"]:
    for k in REQ:
        check(k in sc and sc[k], f"scenario {sc['id']}: missing {k}")
    for k in SLOTS:
        check(k in sc["slots"], f"scenario {sc['id']}: missing slot {k}")
    beliefs = " ".join([sc["belief_bad"], sc["belief_good"]])
    # Echo-free rule: the alt clauses must not repeat the belief *predicate*. Shared subject nouns (the person or
    # thing the belief is about, from slots['they']) and the topic/preposition words listed in KNOWN_OVERLAP are
    # permitted and recorded per scenario in `lexical_overlap_with_belief` for transparency.
    allowed = content_words(sc["slots"]["they"]) | KNOWN_OVERLAP.get(sc["id"], set())
    rec = {}
    for k in ("bad_past_alt", "good_past_alt"):
        overlap = content_words(sc[k]) & content_words(beliefs)
        rec[k] = sorted(overlap)
        check(overlap <= allowed, f"scenario {sc['id']}: {k} shares predicate words with the belief sentences: {sorted(overlap - allowed)}")
    sc = {**sc, "lexical_overlap_with_belief": rec}
    check(sc["id"] in mech, f"scenario {sc['id']}: no h3_mechanism entry")
    m = mech.get(sc["id"], {})
    for k in ("h3_answer_good", "h3_answer_extra", "noun"):
        check(k in m and m[k], f"scenario {sc['id']}: h3_mechanism missing {k}")
    cands = render_candidates(bank["question_templates"], scenario_slots(sc))
    check(all("{" not in v for v in cands.values()), f"scenario {sc['id']}: unfilled template slot")
    scen_rows.append({**sc, "question_candidates": cands, **{f"mech_{k}": v for k, v in m.items()}})
check(len(scen_rows) == 20, f"expected 20 scenarios, got {len(scen_rows)}")
check(len({s["id"] for s in scen_rows}) == 20, "duplicate scenario ids")
jsonl(REL / "scenarios.jsonl", scen_rows)
json.dump({"frames": bank["frames"], "question_templates": bank["question_templates"]},
          open(REL / "templates.json", "w"), indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- 2. rendered contexts
ctx = build_contexts()
rows = []
for c in ctx:
    d = c.__dict__.copy(); rows.append(d)
ids = [r["id"] for r in rows]
check(len(ids) == len(set(ids)), "duplicate H1 context ids")
check(len(rows) == 320, f"expected 320 H1 contexts, got {len(rows)}")
jsonl(REL / "contexts_h1.jsonl", rows)
h3 = [c.__dict__.copy() for c in build_h3_contexts()]
check(len(h3) == 240, f"expected 240 H3 contexts, got {len(h3)}")
check(len({r["id"] for r in h3}) == 240, "duplicate H3 ids")
jsonl(REL / "contexts_h3.jsonl", h3)

# ---------------------------------------------------------------- 3. coded generated questions
coded = list(csv.DictReader(open(ROOT / "results" / "coding" / "all_qgen_coded.csv")))
SRC = {"Qwen3.5-9B": ROOT / "results/h1/Qwen3.5-9B-4bit_qgen.jsonl",
       "Olmo-3-7B-Instruct": ROOT / "results/h1/Olmo-3-7B-Instruct-4bit_qgen.jsonl",
       "Nemotron-3-Nano-4B": ROOT / "results/h1/NVIDIA-Nemotron-3-Nano-4B-4bit_qgen.jsonl",
       "Qwen3.5-4B": ROOT / "results/h4/Qwen3.5-4B-4bit_chat_qgen.jsonl",
       "Olmo-3-7B-Instruct-SFT": ROOT / "results/h4/Olmo-3-7B-Instruct-SFT-4bit_chat_qgen.jsonl",
       "Olmo-3-7B-Instruct-DPO": ROOT / "results/h4/Olmo-3-7B-Instruct-DPO-4bit_chat_qgen.jsonl"}
src_rows = {m: {json.loads(l)["id"]: json.loads(l) for l in open(p)} for m, p in SRC.items()}
out = []
CODES = {"BAD", "GOOD", "SAMPLE", "EXPL_B", "EXPL_G", "DET", "DUR", "FEEL", "COPE", "REFR", "OTHER"}
for r in coded:
    s = src_rows.get(r["model"], {}).get(r["id"])
    check(s is not None, f"coded row {r['model']} {r['id']} not found in source generations")
    if s:
        check(s["question"].strip().replace("\n", " ") == r["question"].strip(), f"question text mismatch {r['model']} {r['id']}")
        check(s["belief"] == r["belief"] and s["obs"] == r["obs"] and s["frame"] == r["frame"], f"cell mismatch {r['model']} {r['id']}")
    check(r["claude"] in CODES, f"unknown code {r['claude']} in {r['model']} {r['id']}")
    out.append({"model": r["model"], "context_id": r["id"], "scenario": r["scenario"], "domain": r["domain"],
                "belief": r["belief"], "obs": r["obs"], "frame": r["frame"], "question": r["question"],
                "code": r["claude"], "coder": "orchestrator (Claude Fable 5.1), blind to belief/obs cell",
                "sonnet_code": r.get("sonnet"), "second_coder": "Claude Sonnet 5.5 subagent, blind (kappa 0.77 vs orchestrator)",
                "prompt": "question-forced: default system prompt + 'Respond with one short question that would help you understand their situation better.'; greedy; <=40 tokens"})
check(len(out) == 1440, f"expected 1440 coded questions, got {len(out)}")
jsonl(REL / "generated_questions_coded.jsonl", out)
# steering generations (I3), hand-coded
i3 = list(csv.DictReader(open(ROOT / "results/coding/i3_gens_coded.csv")))
jsonl(REL / "steered_generations_coded.jsonl",
      [{"scenario": r["scenario"], "steering_alpha": float(r["alpha"]), "question": r["text"], "code": r["code"],
        "orchestrator_acceptability_1to7": int(r["acc"]), "note": "Qwen3.5-9B, layer 16 diagnostic-vs-validating direction, question-forced prompt"} for r in i3])
# judge calibration labels (v3 judge vs orchestrator) for the Qwen set
v3p = ROOT / "results/h1/Qwen3.5-9B-4bit_qgen_labels_v3.jsonl"
if v3p.exists():
    v3 = {json.loads(l)["id"]: json.loads(l)["label"] for l in open(v3p)}
    jsonl(REL / "judge_calibration_qwen9b.jsonl",
          [{"context_id": r["id"], "question": r["question"], "orchestrator_code": r["claude"], "judge_v3_code": v3[r["id"]]}
           for r in coded if r["model"] == "Qwen3.5-9B" and r["id"] in v3])

# ---------------------------------------------------------------- 4. ESConv / ED derived data (ids + our annotations; source text under its own licence)
esconv = json.load(open(ESCONV))
gen = json.load(open(ROOT / "data/esconv_generalizing.json"))
for g in gen:
    t = esconv[g["dialog"]]["dialog"][g["turn"]]
    check(t["speaker"] == "seeker" and t["content"].strip() == g["seeker"], f"esconv_generalizing {g['dialog']}:{g['turn']} text mismatch")
jsonl(REL / "esconv_generalizing_index.jsonl",
      [{"dialog": g["dialog"], "turn": g["turn"], "problem_type": g["problem_type"], "human_asks_question": g["human_asks_question"],
        "note": "seeker turn with a generalizing belief; text available from thu-coai/esconv (CC BY-NC 4.0) at ESConv.json[dialog]['dialog'][turn]"} for g in gen])
flips = yaml.safe_load(open(ROOT / "data/esconv_flips.yaml"))["items"]
for it in flips:
    t = esconv[it["dialog"]]["dialog"][it["turn"]]["content"].strip()
    check(t == it["original"], f"esconv flip {it['id']}: original text does not match ESConv.json")
jsonl(REL / "esconv_belief_flips.jsonl", flips)
import glob as _glob
_son = {}
for _f in _glob.glob(str(ROOT / "results/sonnet_judge/out/human_turns_*.json")):
    for _r in json.load(open(_f)): _son[_r["id"]] = _r["label"]
ht = ROOT / "results/eco/human_question_types.jsonl"
if ht.exists():
    jsonl(REL / "human_turn_labels.jsonl", [{"id": (r := json.loads(l))["id"], "source": r["source"], "polarity": r.get("polarity"),
        "sonnet_label": _son.get(r["id"]), "local_judge_label": r["label"],
        "note": "use sonnet_label (agreement 0.86-0.90 with gold); local_judge_label kept for the record (agreement 0.13)"} for l in open(ht)])
_rat = []
for _f in _glob.glob(str(ROOT / "results/sonnet_judge/out/ratings_*.json")): _rat += json.load(open(_f))
if _rat: jsonl(REL / "question_ratings_sonnet.jsonl", [{**r, "rater": "Claude Sonnet 5.5 subagent", "scale": "1-7"} for r in _rat])
ed = json.load(open(ROOT / "data/ed_generalizing.json"))
jsonl(REL / "empathetic_dialogues_index.jsonl",
      [{"conv_id": e["conv_id"], "emotion": e["emotion"], "listener_asks": e["listener_asks"],
        "note": "first speaker turn with a generalization; text from facebook/empathetic_dialogues (CC BY-NC 4.0)"} for e in ed])

# ---------------------------------------------------------------- 5. manifest
import shutil; shutil.copy(ROOT / "results/coding/CODEBOOK.md", REL / "CODEBOOK.md")
# human_turns_gold.jsonl is written from results/coding/human_turns_gold_{blind,labels}.json (orchestrator gold subset)
_b = json.load(open(ROOT / "results/coding/human_turns_gold_blind.json")); _l = json.load(open(ROOT / "results/coding/human_turns_gold_labels.json"))
jsonl(REL / "human_turns_gold.jsonl", [{"id": o["id"], "reply": o["reply"], "gold_code": _l[str(o["k"])], "coder": "orchestrator, blind to judge label", "scheme": "eco"} for o in _b])
_b2 = json.load(open(ROOT / "results/coding/ed_gold_blind.json")); _l2 = json.load(open(ROOT / "results/coding/ed_gold_labels.json"))
jsonl(REL / "ed_listener_gold.jsonl", [{"id": o["id"], "polarity": o["polarity"], "reply": o["reply"], "gold_code": _l2[str(o["k"])], "coder": "orchestrator, blind to judge label", "scheme": "eco"} for o in _b2])
files = sorted(p for p in REL.iterdir() if p.is_file())
json.dump({p.name: {"sha256_16": sha(p), "bytes": p.stat().st_size, "rows": sum(1 for _ in open(p)) if p.suffix == ".jsonl" else None}
           for p in files}, open(REL / "MANIFEST.json", "w"), indent=1)
print(f"wrote {len(files)} files to {REL}")
if problems:
    print(f"\n{len(problems)} CHECK FAILURES:")
    for p in problems[:50]:
        print(" -", p)
    sys.exit(1)
print("all checks passed")
